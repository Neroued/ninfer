#include "ninfer/distributed/media_transfer.h"

#include "ninfer/core/task_pool.h"
#include "ninfer/net/http.h"
#include "ninfer/net/mux.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::distributed {
namespace {

using net::MuxTag;
using model::RequestId;
using model::VisionRegistration;
using engine::VisionRange;
using Ready                       = engine::VisionTransfer::Ready;
using Session                     = std::shared_ptr<net::MuxSession>;
constexpr std::size_t kChunkBytes = 1U << 20;
constexpr unsigned kCredits       = 4;
constexpr auto kDisconnected      = "DP vision producer disconnected";

// Fixed-width little endian. Variable arrays have a checked 32-bit count, and no
// C++ struct layout, padding or model-private storage is part of the protocol.
struct Writer {
    net::MuxFrame frame;

    explicit Writer(MuxTag tag) { frame.header.tag = tag; }

    void bytes(std::span<const std::byte> b) {
        const auto old = frame.payload.size();
        frame.payload.resize(old + b.size());
        if (!b.empty()) std::memcpy(frame.payload.data() + old, b.data(), b.size());
    }

    void u32(std::uint32_t v) {
        for (unsigned i = 0; i < 32; i += 8) frame.payload.push_back(std::byte(v >> i));
    }

    void u64(std::uint64_t v) {
        u32(v);
        u32(v >> 32);
    }

    void hash(Hash128 h) {
        u64(h.lo);
        u64(h.hi);
    }

    void f64(double v) { u64(std::bit_cast<std::uint64_t>(v)); }

    void send(const Session& session) {
        if (!session->send_frame(std::move(frame))) session->close();
    }
};

struct Reader {
    std::span<const std::byte> data;

    std::uint32_t u32() {
        if (data.size() < 4) throw std::runtime_error("Truncated media frame");
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 4; ++i) v |= std::to_integer<std::uint32_t>(data[i]) << (8 * i);
        data = data.subspan(4);
        return v;
    }

    std::uint64_t u64() {
        auto lo = u32();
        return lo | (std::uint64_t{u32()} << 32);
    }

    Hash128 hash() { return {u64(), u64()}; }

    double f64() { return std::bit_cast<double>(u64()); }

    std::uint32_t count(unsigned width) {
        auto n = u32();
        if (n > data.size() / width) throw std::runtime_error("Invalid media array length");
        return n;
    }

    void finish() const {
        if (!data.empty()) throw std::runtime_error("Trailing media bytes");
    }
};

void encode(Writer& w, const VisionRegistration& reg) {
    w.u32(reg.seq_len);
    w.u64(reg.mrope_handle);
    w.u32(reg.slices.size());
    for (auto& s : reg.slices) {
        w.u64(s.media_handle);
        w.hash(s.cache_key);
        w.u32(s.temporal_index);
        w.u32(s.token_position);
        w.u32(s.token_count);
        w.u32(s.grid_t);
        w.u32(s.grid_h);
        w.u32(s.grid_w);
    }
    w.u32(reg.items.size());
    for (auto& d : reg.items) {
        w.u64(d.media_handle);
        w.hash(d.content_hash);
        w.hash(d.options_hash);
        w.u32(d.video ? 1U : 0U);
        if (!d.video) continue;
        auto& v = d.video->info;
        w.u32(v.width);
        w.u32(v.height);
        w.u32(v.total_frames);
        w.u32(v.sampled_frames);
        w.f64(v.fps);
        w.f64(v.duration);
        w.u32(v.indices.size());
        for (auto i : v.indices) w.u32(i);
        w.u32(d.video->timestamps.size());
        for (auto t : d.video->timestamps) w.f64(t);
    }
}

VisionRegistration decode(Reader& r) {
    VisionRegistration reg;
    reg.seq_len      = r.u32();
    reg.mrope_handle = r.u64();
    reg.slices.resize(r.count(48));
    for (auto& s : reg.slices)
        s = {r.u64(), r.hash(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32()};
    reg.items.resize(r.count(44));
    for (auto& d : reg.items) {
        d.media_handle = r.u64();
        d.content_hash = r.hash();
        d.options_hash = r.hash();
        if (!r.u32()) continue;
        auto video       = std::make_shared<model::RemoteMediaDescriptor::Video>();
        auto& v          = video->info;
        v.width          = r.u32();
        v.height         = r.u32();
        v.total_frames   = r.u32();
        v.sampled_frames = r.u32();
        v.fps            = r.f64();
        v.duration       = r.f64();
        v.indices.resize(r.count(4));
        for (auto& i : v.indices) i = r.u32();
        video->timestamps.resize(r.count(8));
        for (auto& t : video->timestamps) t = r.f64();
        d.video = std::move(video);
    }
    r.finish();
    return reg;
}

// The mux strand owns the queue, the optimistic content directory and all requests.
// Each chunk consumes one credit, so cancellation and new work can interleave with
// even the largest video without buffering it again in the socket's send queue.
struct Sender {
    struct Request {
        std::shared_ptr<const VisionRegistration> reg;
        Ready ready;
        std::uint64_t window = 0;
        bool registered      = false;
        VisionRange range{};
    };

    struct Upload {
        RequestId id;
        std::size_t item = 0, offset = 0;
    };

    Session session;
    std::unordered_map<RequestId, Request> requests;
    std::unordered_map<Hash128, std::uint64_t> known;
    std::deque<Upload> uploads;
    unsigned credits     = kCredits;
    std::uint64_t serial = 0;
    std::atomic<bool> alive{false};
    std::atomic<std::uint64_t> payload{0}, chunks{0}, registrations{0}, windows{0}, repairs{0};

    void fail() {
        alive.store(false, std::memory_order_release);
        for (auto& [id, req] : requests)
            if (req.ready) req.ready(kDisconnected);
        requests.clear();
        uploads.clear();
        known.clear();
    }

    void window(RequestId id, Request& req) {
        Writer w(MuxTag::MediaPrepare);
        w.u64(id);
        w.u64(req.window);
        w.u32(req.range.begin);
        w.u32(req.range.current_end);
        w.u32(req.range.horizon_end);
        w.send(session);
        ++windows;
    }

    void pump() {
        while (!uploads.empty()) {
            auto& upload = uploads.front();
            auto it      = requests.find(upload.id);
            if (it == requests.end()) {
                uploads.pop_front();
                continue;
            }
            auto& req       = it->second;
            const auto& reg = *req.reg;
            while (upload.item < reg.items.size()) {
                const auto& d = reg.items[upload.item];
                if (known.contains(d.content_hash)) {
                    ++upload.item;
                    continue;
                }
                if (!credits) return;
                auto b       = std::as_bytes(std::span(d.snapshot->bytes));
                const auto n = std::min(kChunkBytes, b.size() - upload.offset);
                Writer w(MuxTag::MediaBlobChunk);
                w.u64(upload.id);
                w.hash(d.content_hash);
                w.u64(b.size());
                w.u64(upload.offset);
                w.bytes(b.subspan(upload.offset, n));
                w.send(session);
                --credits;
                ++chunks;
                payload += n;
                upload.offset += n;
                if (upload.offset == b.size()) {
                    known.emplace(d.content_hash, ++serial);
                    upload.offset = 0;
                    ++upload.item;
                }
            }
            Writer w(MuxTag::MediaRegister);
            w.u64(upload.id);
            w.u64(serial);
            encode(w, reg);
            w.send(session);
            ++registrations;
            req.registered = true;
            if (req.ready) window(upload.id, req);
            uploads.pop_front();
        }
    }

    void prepare(RequestId id, std::shared_ptr<const VisionRegistration> reg, VisionRange range,
                 Ready done) {
        if (!session->alive()) {
            done(kDisconnected);
            return;
        }
        auto [it, first] = requests.try_emplace(id);
        auto& req        = it->second;
        if (first) req.reg = std::move(reg);
        req.range  = range;
        req.window = ++serial;
        req.ready  = std::move(done);
        if (req.registered)
            window(id, req);
        else if (first) {
            uploads.push_back({id});
            pump();
        }
    }

    void release(RequestId id, bool drop) {
        auto it = requests.find(id);
        if (it == requests.end()) return;
        it->second.ready = {};
        Writer w(drop ? MuxTag::MediaDrop : MuxTag::MediaReleaseDecoded);
        w.u64(id);
        w.send(session);
        if (drop) {
            requests.erase(it);
            std::erase_if(uploads, [id](auto& u) { return u.id == id; });
            pump();
        }
    }

    void receive(net::MuxFrame frame) {
        Reader r{frame.payload};
        switch (frame.header.tag) {
        case MuxTag::MediaChunkAck:
            if (credits == kCredits) throw std::runtime_error("Unexpected media credit");
            ++credits;
            pump();
            break;
        case MuxTag::MediaEvicted:
            known.erase(r.hash());
            break;
        case MuxTag::MediaNeedBlobs: {
            auto id      = r.u64();
            auto version = r.u64();
            for (auto n = r.count(16); n; --n) {
                auto it = known.find(r.hash());
                // A concurrent repair can already have republished this hash.
                if (it != known.end() && it->second <= version) known.erase(it);
            }
            if (auto it = requests.find(id); it != requests.end()) {
                ++repairs;
                it->second.registered = false;
                uploads.push_back({id});
                pump();
            }
            break;
        }
        case MuxTag::MediaReady: {
            auto it  = requests.find(r.u64());
            auto seq = r.u64();
            if (it != requests.end() && it->second.window == seq && it->second.ready) {
                auto done = std::exchange(it->second.ready, {});
                done(std::string(reinterpret_cast<const char*>(r.data.data()), r.data.size()));
            }
            return;
        }
        default:
            throw std::runtime_error("Unknown media response");
        }
        r.finish();
    }
};

} // namespace

struct MediaTransferHub::Impl {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Sender> peers;
    std::unordered_map<std::uint64_t, Session> pending;
    net::HttpServer server;

    Impl(std::string host, std::uint32_t replicas)
        : peers(replicas),
          server(
              {.bind_host = std::move(host), .io_threads = std::min(replicas, 4U)},
              [](auto, auto stream) { stream->send_response({.status = 404, .body = {}}); },
              [this](Session s) { accept(std::move(s)); }) {
        server.start();
    }

    ~Impl() {
        server.stop();
        for (auto& peer : peers) peer.fail();
    }

    void accept(Session s) {
        const auto key = s->session_id();
        {
            std::lock_guard lock(mutex);
            pending.emplace(key, s);
        }
        auto bound = std::make_shared<Sender*>(nullptr);
        s->set_callbacks(
            [this, key, bound](net::MuxFrame f) {
                try {
                    if (*bound) {
                        (*bound)->receive(std::move(f));
                        return;
                    }
                    Reader r{f.payload};
                    auto dp = r.u32();
                    r.finish();
                    std::lock_guard lock(mutex);
                    if (f.header.tag != MuxTag::Hello || !dp || dp >= peers.size() ||
                        peers[dp].session) {
                        pending.at(key)->close();
                        return;
                    }
                    *bound            = &peers[dp];
                    (*bound)->session = pending.extract(key).mapped();
                    (*bound)->alive.store(true, std::memory_order_release);
                    cv.notify_all();
                } catch (...) {
                    if (*bound)
                        (*bound)->session->close();
                    else {
                        std::lock_guard lock(mutex);
                        pending.at(key)->close();
                    }
                }
            },
            [this, key, bound](std::string) {
                if (*bound)
                    (*bound)->fail();
                else {
                    std::lock_guard lock(mutex);
                    pending.erase(key);
                }
            });
        s->start();
    }
};

MediaTransferHub::MediaTransferHub(std::string host, std::uint32_t replicas)
    : impl_(std::make_unique<Impl>(std::move(host), replicas)) {}

MediaTransferHub::~MediaTransferHub() = default;

std::uint16_t MediaTransferHub::port() const { return impl_->server.port(); }

void MediaTransferHub::wait_connected(std::chrono::milliseconds timeout) {
    std::unique_lock lock(impl_->mutex);
    if (!impl_->cv.wait_for(lock, timeout, [this] {
            return std::all_of(impl_->peers.begin() + 1, impl_->peers.end(),
                               [](auto& p) { return p.session != nullptr; });
        }))
        throw std::runtime_error("Timed out waiting for DP vision producers");
}

bool MediaTransferHub::peer_alive(std::uint32_t dp) const noexcept {
    return dp < impl_->peers.size() &&
           impl_->peers[dp].alive.load(std::memory_order_acquire);
}

void MediaTransferHub::prepare(std::uint32_t dp, RequestId id,
                               std::shared_ptr<const VisionRegistration> reg, VisionRange range,
                               Ready ready) {
    auto& p = impl_->peers.at(dp);
    p.session->post([&p, id, reg = std::move(reg), range, ready = std::move(ready)]() mutable {
        p.prepare(id, std::move(reg), range, std::move(ready));
    });
}

void MediaTransferHub::release_decoded(std::uint32_t dp, RequestId id) {
    auto& p = impl_->peers.at(dp);
    p.session->post([&p, id] { p.release(id, false); });
}

void MediaTransferHub::drop(std::uint32_t dp, RequestId id) {
    auto& p = impl_->peers.at(dp);
    p.session->post([&p, id] { p.release(id, true); });
}

MediaTransferStats MediaTransferHub::stats(std::uint32_t dp) const {
    auto& p = impl_->peers.at(dp);
    return {p.payload, p.chunks, p.registrations, p.windows, p.repairs};
}

namespace {

// Active registrations pin snapshots independently of the cold LRU. A partial
// upload belongs to exactly one request and never enters the content directory.
struct RemoteSnapshotCache {
    struct Entry {
        std::shared_ptr<const media::CompressedMedia> snapshot;
        std::size_t references = 0;
        std::list<Hash128>::iterator cold;
    };

    std::unordered_map<Hash128, Entry> entries;
    std::list<Hash128> lru;
    std::size_t bytes = 0;
    std::size_t budget;

    explicit RemoteSnapshotCache(std::size_t capacity) : budget(capacity) {}

    using Pins = std::unordered_set<Hash128>;

    std::shared_ptr<const media::CompressedMedia>
    retain(Hash128 hash, Pins& pins, std::shared_ptr<const media::CompressedMedia> supplied = {}) {
        auto it = entries.find(hash);
        if (it == entries.end()) {
            if (!supplied) return {};
            it                  = entries.try_emplace(hash).first;
            it->second.snapshot = std::move(supplied);
            it->second.cold     = lru.end();
        }
        auto& entry = it->second;
        if (pins.insert(hash).second && !entry.references++ && entry.cold != lru.end()) {
            lru.erase(entry.cold);
            bytes -= entry.snapshot->bytes.size();
            entry.cold = lru.end();
        }
        return entry.snapshot;
    }

    void release(const Pins& pins, const Session& session) {
        for (auto h : pins) {
            auto& e = entries.at(h);
            if (--e.references) continue;
            bytes += e.snapshot->bytes.size();
            e.cold = lru.insert(lru.end(), h);
        }
        while (bytes > budget) {
            auto h = lru.front();
            bytes -= entries.at(h).snapshot->bytes.size();
            entries.erase(h);
            lru.pop_front();
            Writer w(MuxTag::MediaEvicted);
            w.hash(h);
            w.send(session);
        }
    }
};
} // namespace

struct MediaTransferClient::Impl {
    struct Job {
        std::atomic<bool> cancelled{false};
        std::size_t first, end;
        bool current = false, started = false;
    };

    struct Request {
        std::shared_ptr<void> guard;
        RemoteSnapshotCache::Pins pins;
        std::shared_ptr<media::CompressedMedia> partial;
        std::uint64_t total = 0;
        std::vector<model::MultimodalSliceRef> slices;
        std::unordered_map<std::size_t, std::shared_ptr<Job>> jobs;
        std::uint64_t window = 0;
        std::string error;

        void cancel() {
            for (auto& [i, job] : jobs) job->cancelled = true;
            jobs.clear();
            window = 0;
        }
    };

    model::MultimodalPreprocessor& processor;
    mutable std::mutex mutex;
    RemoteSnapshotCache cache;
    std::unordered_map<RequestId, Request> requests;
    // Guards kept alive across unexpected disconnect until the worker control loop drains.
    std::vector<std::shared_ptr<void>> retained_guards;
    TaskPool pool{{4, 4, {}, {}}};
    unsigned active = 0;
    Session session;
    bool stopping = false;
    // Join the mux callbacks before releasing the session and request storage.
    net::MuxClient client;

    Impl(std::string_view host, std::uint16_t port, std::uint32_t replica,
         model::MultimodalPreprocessor& mm, std::size_t budget, std::uint32_t timeout)
        : processor(mm), cache(budget) {
        session = client.connect(host, port, "/internal/media", {}, timeout);
        session->set_callbacks(
            [this](net::MuxFrame frame) {
                std::lock_guard lock(mutex);
                try {
                    receive(std::move(frame));
                } catch (...) { session->close(); }
            },
            [this](std::string) {
                std::lock_guard lock(mutex);
                for (auto& [id, req] : requests) {
                    req.cancel();
                    if (req.guard) retained_guards.push_back(std::move(req.guard));
                }
                requests.clear();
                cache.entries.clear();
                cache.lru.clear();
                cache.bytes = 0;
            });
        session->start();
        Writer hello(MuxTag::Hello);
        hello.u32(replica);
        hello.send(session);
    }

    ~Impl() {
        session->close();
        {
            std::lock_guard lock(mutex);
            stopping = true;
            for (auto& [id, req] : requests) req.cancel();
        }
        pool.shutdown();
    }

    void blob(Request& req, Reader& r) {
        const auto hash  = r.hash();
        const auto total = r.u64(), offset = r.u64();
        if (!offset) {
            req.total                 = total;
            req.partial               = std::make_shared<media::CompressedMedia>();
            req.partial->content_hash = hash;
        }
        auto& b = req.partial;
        if (!b || req.total != total || b->content_hash != hash || offset != b->bytes.size() ||
            offset >= total ||
            r.data.size() != std::min<std::uint64_t>(kChunkBytes, total - offset))
            throw std::runtime_error("Invalid compressed media chunk");
        b->bytes.resize(offset + r.data.size());
        std::memcpy(b->bytes.data() + offset, r.data.data(), r.data.size());
        if (b->bytes.size() == total) {
            if (hash128(std::as_bytes(std::span(b->bytes))) != hash)
                throw std::runtime_error("Compressed media hash mismatch");
            cache.retain(hash, req.pins, std::move(b));
        }
        Writer(MuxTag::MediaChunkAck).send(session);
    }

    void bind(RequestId id, Request& req, Reader& r) {
        auto version = r.u64();
        auto reg     = decode(r);
        std::unordered_set<Hash128> missing;
        for (auto& item : reg.items) {
            item.snapshot = cache.retain(item.content_hash, req.pins);
            if (!item.snapshot) missing.insert(item.content_hash);
        }
        if (!missing.empty()) {
            Writer w(MuxTag::MediaNeedBlobs);
            w.u64(id);
            w.u64(version);
            w.u32(missing.size());
            for (auto h : missing) w.hash(h);
            w.send(session);
            return;
        }
        try {
            req.guard  = processor.register_remote(reg);
            req.slices = std::move(reg.slices);
        } catch (const std::exception& ex) { req.error = ex.what(); }
    }

    void notify(RequestId id, Request& req) {
        if (!req.window) return;
        if (req.error.empty()) {
            for (auto& [index, job] : req.jobs)
                if (job->current) return;
        }
        Writer w(MuxTag::MediaReady);
        w.u64(id);
        w.u64(std::exchange(req.window, 0));
        w.bytes(std::as_bytes(std::span(req.error)));
        w.send(session);
    }

    // Do not enqueue lookahead behind a long FIFO. Fill only free worker slots,
    // and promote already scheduled ranges when the next window arrives.
    void dispatch() {
        for (bool current : {true, false}) {
            for (auto& [id, req] : requests) {
                if (active >= 4 || stopping) return;
                if (!req.error.empty()) continue;
                for (auto& [index, job] : req.jobs) {
                    if (job->started || job->current != current) continue;
                    job->started = true;
                    ++active;
                    pool.enqueue([this, id = id, job = job, guard = req.guard,
                                  work = std::vector(req.slices.begin() + index,
                                                     req.slices.begin() + job->end)]() mutable {
                        std::string error;
                        try {
                            processor.materialize_slices(work,
                                                         [&] { return job->cancelled.load(); });
                        } catch (const std::exception& ex) { error = ex.what(); } catch (...) {
                            error = "Remote vision preparation failed";
                        }
                        guard.reset();
                        std::lock_guard lock(mutex);
                        --active;
                        if (!job->cancelled) {
                            auto& request = requests.at(id);
                            request.jobs.erase(job->first);
                            if (!error.empty()) request.error = std::move(error);
                            notify(id, request);
                        }
                        dispatch();
                    });
                    if (active >= 4) return;
                }
            }
        }
    }

    void prepare(RequestId id, Request& req, Reader& r) {
        auto seq = r.u64();
        VisionRange range{r.u32(), r.u32(), r.u32()};
        r.finish();
        if (!req.guard && req.error.empty()) return; // NeedBlobs repair resends this window.
        req.window   = seq;
        auto& slices = req.slices;
        for (std::size_t i = 0; i < slices.size();) {
            auto& first = slices[i];
            if (first.token_position >= range.horizon_end) break;
            if (auto it = req.jobs.find(i); it != req.jobs.end()) {
                it->second->current = first.token_position < range.current_end;
                i                   = it->second->end;
                continue;
            }
            if (first.token_position + first.token_count <= range.begin) {
                ++i;
                continue;
            }
            bool current = first.token_position < range.current_end;
            auto limit   = current ? range.current_end : range.horizon_end;
            auto ready   = [&](const auto& s) {
                auto begin = std::max(range.begin, s.token_position);
                auto end   = std::min(limit, s.token_position + s.token_count);
                return processor.is_slice_ready(s, begin - s.token_position, end - begin);
            };
            if (ready(first)) {
                ++i;
                continue;
            }
            auto last = i + 1;
            while (last < slices.size() && slices[last].token_position < limit &&
                   slices[last].media_handle == first.media_handle && !req.jobs.contains(last) &&
                   !ready(slices[last]))
                ++last;
            auto& job    = req.jobs[i];
            job          = std::make_shared<Job>();
            job->first   = i;
            job->end     = last;
            job->current = current;
            i            = last;
        }
        notify(id, req);
        dispatch();
    }

    void receive(net::MuxFrame f) {
        if (stopping) return;
        Reader r{f.payload};
        auto id = r.u64();
        switch (f.header.tag) {
        case MuxTag::MediaBlobChunk:
            blob(requests[id], r);
            break;
        case MuxTag::MediaRegister:
            bind(id, requests[id], r);
            break;
        case MuxTag::MediaPrepare:
            prepare(id, requests.at(id), r);
            break;
        case MuxTag::MediaReleaseDecoded:
        case MuxTag::MediaDrop: {
            r.finish();
            auto it = requests.find(id);
            if (it == requests.end()) break;
            auto& req = it->second;
            req.cancel();
            if (f.header.tag == MuxTag::MediaDrop) {
                req.guard.reset();
                cache.release(req.pins, session);
                requests.erase(it);
            } else
                processor.release_slices(req.slices);
            break;
        }
        default:
            throw std::runtime_error("Unknown media command");
        }
    }
};

MediaTransferClient::MediaTransferClient(std::string_view host, std::uint16_t port,
                                         std::uint32_t replica,
                                         model::MultimodalPreprocessor& processor,
                                         std::size_t budget, std::uint32_t timeout)
    : impl_(std::make_unique<Impl>(host, port, replica, processor, budget, timeout)) {}

MediaTransferClient::~MediaTransferClient() = default;

MediaProducerStats MediaTransferClient::stats() const {
    std::lock_guard lock(impl_->mutex);
    auto& c      = impl_->cache;
    auto partial = std::size_t{0};
    for (auto& [id, req] : impl_->requests)
        if (req.partial) partial += req.partial->bytes.size();
    return {impl_->requests.size(), c.entries.size() - c.lru.size(), c.bytes, partial};
}

} // namespace ninfer::distributed
