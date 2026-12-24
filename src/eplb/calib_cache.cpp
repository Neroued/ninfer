#include "ninfer/eplb/planner.h"
#include "ninfer/json/json.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

namespace ninfer::eplb {
namespace {
namespace fs = std::filesystem;
using Word   = std::uint32_t;

// SHA-256 on the short, canonical JSON key. All message and digest words are big-endian.
std::string sha256(std::string data) {
    static constexpr Word constants[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    std::array<Word, 8> state{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const std::uint64_t bits = data.size() * 8;
    data.push_back(static_cast<char>(0x80));
    while (data.size() % 64 != 56) data.push_back(0);
    for (int i = 56; i >= 0; i -= 8) data.push_back(static_cast<char>(bits >> i));
    using std::rotr;
    for (std::size_t offset = 0; offset < data.size(); offset += 64) {
        Word w[64]{};
        for (int i = 0; i < 64; ++i)
            w[i / 4] = w[i / 4] << 8 | static_cast<unsigned char>(data[offset + i]);
        for (int i = 16; i < 64; ++i) {
            const auto x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[i - 7] +
                   (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (int i = 0; i < 64; ++i) {
            const auto t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) +
                            constants[i] + w[i];
            const auto t2 =
                (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        const Word delta[] = {a, b, c, d, e, f, g, h};
        for (int i = 0; i < 8; ++i) state[i] += delta[i];
    }
    std::string hex;
    for (auto v : state)
        for (int i = 28; i >= 0; i -= 4) hex.push_back("0123456789abcdef"[(v >> i) & 15]);
    return hex;
}

constexpr std::pair<std::string_view, double CalibratedCurve::*> fields[] = {
    {"t_fixed_0", &CalibratedCurve::t_fixed_0},   {"alpha_T", &CalibratedCurve::alpha_T},
    {"beta_tail", &CalibratedCurve::beta_tail},   {"n_knee", &CalibratedCurve::n_knee},
    {"tail_slope", &CalibratedCurve::tail_slope}, {"k_metro", &CalibratedCurve::k_metro},
    {"n_split", &CalibratedCurve::n_split}};

bool usable(const CalibratedCurve& c) {
    for (auto [key, field] : fields) {
        if (!std::isfinite(c.*field) || c.*field < 0) return false;
    }
    return c.valid() && c.xs == CalibratedCurve{}.xs &&
           std::is_sorted(c.t_hat.begin(), c.t_hat.end()) &&
           std::ranges::all_of(c.t_hat, [](double v) { return std::isfinite(v); });
}
} // namespace

std::string compute_calib_cache_hash(const CalibCacheKey& key) {
    std::string bytes;
    json::Writer w(bytes);
    const auto& s = key.signature;
    w.begin_arr();
    w.val_str(key.gpu_sku_fingerprint);
    w.val_u64(key.ep_size);
    w.val_u64(key.etp_size);
    w.val_str(key.moe_backend_name);
    w.val_u64(static_cast<Word>(s.gate_up_format));
    w.val_u64(static_cast<Word>(s.gate_up_layout));
    w.val_u64(static_cast<Word>(s.down_format));
    w.val_u64(static_cast<Word>(s.down_layout));
    w.val_u64(s.prepared_storage_tag);
    w.val_u64(s.hidden_size);
    w.val_u64(s.local_inter_size);
    w.val_u64(s.global_experts);
    w.val_u64(s.top_k);
    w.val_bool(s.split_gate_up);
    w.val_bool(s.has_matrix_scales);
    w.val_u64(s.slot_bytes);
    w.val_str(key.kernel_build_fingerprint);
    w.end_arr();
    return sha256(std::move(bytes));
}

fs::path resolve_calib_cache_dir(std::string_view dir) {
    if (!dir.empty()) return fs::path(dir);
    const auto* home = std::getenv("HOME");
    if (!home || !*home) return {};
    return fs::path(home) / ".cache" / "ninfer" / "eplb_calib";
}

std::optional<CalibratedCurve> load_calibrated_curve(const fs::path& dir,
                                                     const CalibCacheKey& key) {
    if (dir.empty()) return {};
    const auto hash = compute_calib_cache_hash(key);
    std::ifstream in(dir / (hash + ".json"), std::ios::binary);
    if (!in) return {};
    std::string bytes(std::istreambuf_iterator<char>(in), {});
    try {
        const auto doc    = json::Doc::parse(bytes);
        const auto root   = doc.root();
        const auto values = root.at("t_hat");
        if (root.at("hash").as_string() != hash || values.size() != kProbeAnchorCount) return {};
        CalibratedCurve c;
        for (std::size_t i = 0; i < kProbeAnchorCount; ++i) c.t_hat[i] = values.at(i).as_f64();
        for (auto [name, field] : fields) c.*field = root.at(name).as_f64();
        if (usable(c)) return c;
    } catch (const json::JsonError&) {
        // A truncated or obsolete cache entry is a miss.
    }
    return {};
}

bool save_calibrated_curve(const fs::path& dir, const CalibCacheKey& key,
                           const CalibratedCurve& c) {
    if (dir.empty() || !usable(c)) return false;
    const auto hash = compute_calib_cache_hash(key);
    std::string bytes;
    json::Writer w(bytes);
    w.begin_obj();
    w.key("hash");
    w.val_str(hash);
    w.key("t_hat");
    w.begin_arr();
    for (auto t : c.t_hat) w.val_f64(t);
    w.end_arr();
    for (auto [name, field] : fields) {
        w.key(name);
        w.val_f64(c.*field);
    }
    w.end_obj();
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    const auto dest = dir / (hash + ".json");
    auto tmp        = dest.string() + ".XXXXXX";
    const auto fd   = mkstemp(tmp.data());
    if (fd < 0) return false;
    const auto written = write(fd, bytes.data(), bytes.size());
    if (close(fd) == 0 && written == static_cast<ssize_t>(bytes.size())) {
        fs::rename(tmp, dest, ec);
        if (!ec) return true;
    }
    fs::remove(tmp, ec);
    return false;
}
} // namespace ninfer::eplb
