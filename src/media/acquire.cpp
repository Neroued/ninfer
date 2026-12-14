#include "ninfer/media/acquire.h"

#include <curl/curl.h>

#include <arpa/inet.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::media {
namespace {

using Clock = std::chrono::steady_clock;

void check_control(const MediaAcquirePolicy& policy) {
    if (policy.is_cancelled && policy.is_cancelled()) {
        throw RequestError(RequestErrorKind::Cancelled, "media acquisition was cancelled");
    }
    if (policy.deadline != Clock::time_point{} && Clock::now() >= policy.deadline) {
        throw RequestError(RequestErrorKind::Cancelled,
                           "media acquisition exceeded request deadline");
    }
}

long bounded_timeout_ms(const MediaAcquirePolicy& policy, int configured) {
    if (policy.deadline == Clock::time_point{}) { return configured; }
    check_control(policy);
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(policy.deadline - Clock::now())
            .count();
    return std::min<long>(configured, std::max<std::int64_t>(1, remaining));
}

std::vector<std::uint8_t> decode_base64(std::string_view text, std::size_t limit) {
    static constexpr std::array<std::int8_t, 256> table = [] {
        std::array<std::int8_t, 256> out{};
        out.fill(-1);
        for (int i = 0; i < 26; ++i) {
            out[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
            out[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            out[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
        }
        out['-'] = out[static_cast<std::size_t>('+')] = 62;
        out['_'] = out[static_cast<std::size_t>('/')] = 63;
        return out;
    }();

    std::vector<std::uint8_t> out;
    out.reserve(std::min(limit, text.size() * 3 / 4));
    std::uint32_t bits = 0;
    int count          = 0;
    bool padded        = false;
    for (const unsigned char c : text) {
        if (c == '=') {
            padded = true;
            continue;
        }
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { continue; }
        if (padded || table[c] < 0) { throw std::invalid_argument("malformed base64 media data"); }
        bits = (bits << 6U) | static_cast<std::uint32_t>(table[c]);
        count += 6;
        if (count >= 8) {
            count -= 8;
            if (out.size() == limit)
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                   "media data exceeds byte limit");
            out.push_back(static_cast<std::uint8_t>((bits >> count) & 0xffU));
        }
    }
    if (count >= 6) { throw std::invalid_argument("malformed base64 media padding"); }
    return out;
}

bool private_ipv4(std::uint32_t address) {
    const std::uint32_t a = ntohl(address);
    return (a >> 24U) == 0 || (a >> 24U) == 10 || (a >> 24U) == 127 || (a >> 16U) == 0xa9fe ||
           (a >> 20U) == 0xac1 || (a >> 16U) == 0xc0a8 || (a >> 22U) == 0x0191 ||
           (a >> 17U) == 0x6309 || (a >> 24U) >= 224;
}

bool private_address(const sockaddr* address) {
    if (address->sa_family == AF_INET) {
        return private_ipv4(reinterpret_cast<const sockaddr_in*>(address)->sin_addr.s_addr);
    }
    if (address->sa_family != AF_INET6) { return true; }
    const in6_addr& a = reinterpret_cast<const sockaddr_in6*>(address)->sin6_addr;
    if (IN6_IS_ADDR_UNSPECIFIED(&a) || IN6_IS_ADDR_LOOPBACK(&a) || IN6_IS_ADDR_LINKLOCAL(&a) ||
        IN6_IS_ADDR_MULTICAST(&a) || (a.s6_addr[0] & 0xfeU) == 0xfcU) {
        return true;
    }
    if (IN6_IS_ADDR_V4MAPPED(&a)) {
        std::uint32_t v4 = 0;
        std::memcpy(&v4, &a.s6_addr[12], sizeof(v4));
        return private_ipv4(v4);
    }
    return false;
}

struct UrlParts {
    std::string scheme;
    std::string host;
    std::string port;
};

std::string curlu_part(CURLU* url, CURLUPart part, unsigned flags = 0) {
    char* raw            = nullptr;
    const CURLUcode code = curl_url_get(url, part, &raw, flags);
    if (code != CURLUE_OK || raw == nullptr) { return {}; }
    std::string out(raw);
    curl_free(raw);
    return out;
}

void validate_url(std::string_view value) {
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> url(curl_url(), curl_url_cleanup);
    if (!url ||
        curl_url_set(url.get(), CURLUPART_URL, std::string(value).c_str(), 0) != CURLUE_OK) {
        throw std::invalid_argument("invalid media URL");
    }
    UrlParts out;
    out.scheme             = curlu_part(url.get(), CURLUPART_SCHEME);
    out.host               = curlu_part(url.get(), CURLUPART_HOST);
    out.port               = curlu_part(url.get(), CURLUPART_PORT, CURLU_DEFAULT_PORT);
    const std::string user = curlu_part(url.get(), CURLUPART_USER);
    if ((out.scheme != "http" && out.scheme != "https") || out.host.empty() || out.port.empty() ||
        !user.empty() || !curlu_part(url.get(), CURLUPART_PASSWORD).empty()) {
        throw std::invalid_argument("media URL must be credential-free HTTP(S)");
    }
}

// Validate the address chosen by libcurl after DNS resolution on every socket,
// including retries. No second resolution can change the checked destination.
curl_socket_t open_public_socket(void*, curlsocktype, struct curl_sockaddr* target) noexcept {
    if (private_address(&target->addr)) return CURL_SOCKET_BAD;
    return ::socket(target->family, target->socktype, target->protocol);
}

struct CurlBuffer {
    std::vector<std::uint8_t> bytes;
    std::size_t limit = 0;
};

int curl_progress(void* opaque, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    const auto& policy = *static_cast<const MediaAcquirePolicy*>(opaque);
    try {
        return (policy.is_cancelled && policy.is_cancelled()) ||
                       (policy.deadline != Clock::time_point{} && Clock::now() >= policy.deadline)
                   ? 1
                   : 0;
    } catch (...) { return 1; }
}

std::size_t curl_write(char* data, std::size_t size, std::size_t count, void* opaque) {
    auto& out = *static_cast<CurlBuffer*>(opaque);
    if (size != 0 && count > std::numeric_limits<std::size_t>::max() / size) { return 0; }
    const std::size_t amount = size * count;
    if (amount > out.limit - std::min(out.limit, out.bytes.size())) { return 0; }
    try {
        out.bytes.insert(out.bytes.end(), reinterpret_cast<std::uint8_t*>(data),
                         reinterpret_cast<std::uint8_t*>(data) + amount);
    } catch (...) { return 0; }
    return amount;
}

std::vector<std::uint8_t> fetch_url(std::string url, const MediaAcquirePolicy& policy) {
    static std::once_flag init;
    std::call_once(init, [] {
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
            throw RequestError(RequestErrorKind::InvalidMedia, "failed to initialize libcurl");
        }
    });

    for (int redirect = 0; redirect <= policy.max_redirects; ++redirect) {
        check_control(policy);
        validate_url(url);
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(),
                                                                 curl_easy_cleanup);
        if (!curl) {
            throw RequestError(RequestErrorKind::InvalidMedia, "failed to create libcurl handle");
        }
        CurlBuffer buffer{.bytes = {}, .limit = policy.max_bytes};
        curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT_MS,
                         bounded_timeout_ms(policy, policy.connect_timeout_ms));
        curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS,
                         bounded_timeout_ms(policy, policy.timeout_ms));
        curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYHOST, 2L);
        curl_easy_setopt(curl.get(), CURLOPT_PROXY, "");
        if (!policy.allow_private_networks)
            curl_easy_setopt(curl.get(), CURLOPT_OPENSOCKETFUNCTION, open_public_socket);
        curl_easy_setopt(curl.get(), CURLOPT_MAXFILESIZE_LARGE,
                         static_cast<curl_off_t>(policy.max_bytes));
        curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, curl_write);
        curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buffer);
        curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, curl_progress);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &policy);
        curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "ninfer/vision");
        const CURLcode code = curl_easy_perform(curl.get());
        if (code != CURLE_OK) {
            check_control(policy);
            if (code == CURLE_OPERATION_TIMEDOUT) {
                throw RequestError(RequestErrorKind::InvalidMedia,
                                   "media URL fetch timed out: " +
                                       std::string(curl_easy_strerror(code)));
            }
            if (code == CURLE_FILESIZE_EXCEEDED || code == CURLE_WRITE_ERROR) {
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                   "media URL exceeds byte limit");
            }
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "failed to fetch media URL: " +
                                   std::string(curl_easy_strerror(code)));
        }
        long status = 0;
        curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
        if (status >= 200 && status < 300) {
            check_control(policy);
            return std::move(buffer.bytes);
        }
        if (status < 300 || status >= 400 || redirect == policy.max_redirects) {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "media URL returned HTTP " + std::to_string(status));
        }
        char* next = nullptr;
        curl_easy_getinfo(curl.get(), CURLINFO_REDIRECT_URL, &next);
        if (next == nullptr || *next == '\0') {
            throw RequestError(RequestErrorKind::InvalidMedia,
                               "media URL redirect has no location");
        }
        url = next;
    }
    throw RequestError(RequestErrorKind::InvalidMedia, "too many media URL redirects");
}

std::vector<std::uint8_t> read_path(std::string_view uri, const MediaAcquirePolicy& policy) {
    if (!policy.allow_local_files) throw std::invalid_argument("local media files disabled");
    const std::filesystem::path path(uri);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
        throw std::invalid_argument("media path is not a regular file");
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::invalid_argument("failed to open media file");
    const auto end = stream.tellg();
    if (end < 0) throw std::invalid_argument("failed to inspect media file");
    if (static_cast<std::uintmax_t>(end) > policy.max_bytes)
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, "media file exceeds byte limit");
    stream.seekg(0);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), end))
        throw std::invalid_argument("failed to read media file");
    return bytes;
}

} // namespace

std::string sanitize_media_uri_for_error(std::string_view uri) {
    if (uri.starts_with("data:")) return "data:[redacted]";
    uri = uri.substr(0, uri.find_first_of("?#"));
    if (const auto at = uri.rfind('@'); at != uri.npos) {
        const auto scheme = uri.find("://");
        return (scheme < at ? std::string(uri.substr(0, scheme + 3)) : "") +
               std::string(uri.substr(at + 1));
    }
    return std::string(uri);
}

std::vector<std::uint8_t> acquire_media(std::string_view uri, const MediaAcquirePolicy& policy) {
    check_control(policy);
    try {
        std::vector<std::uint8_t> bytes;
        if (uri.starts_with("data:")) {
            const auto comma = uri.find(',');
            if (comma == uri.npos || !uri.substr(0, comma).ends_with(";base64"))
                throw std::invalid_argument("expected base64 data URI");
            bytes = decode_base64(uri.substr(comma + 1), policy.max_bytes);
        } else if (uri.starts_with("file://")) {
            bytes = read_path(uri.substr(7), policy);
        } else if (uri.find("://") != uri.npos) {
            bytes = fetch_url(std::string(uri), policy);
        } else {
            bytes = read_path(uri, policy);
        }
        check_control(policy);
        if (bytes.empty()) throw std::invalid_argument("media source is empty");
        return bytes;
    } catch (const std::invalid_argument& ex) {
        throw RequestError(RequestErrorKind::InvalidMedia,
                           std::string(ex.what()) + " (" + sanitize_media_uri_for_error(uri) + ")");
    }
}

} // namespace ninfer::media
