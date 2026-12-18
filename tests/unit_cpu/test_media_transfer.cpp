#include "ninfer/distributed/media_transfer.h"

#include <doctest.h>

#include <atomic>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace {

using namespace ninfer;
using namespace ninfer::distributed;
using namespace std::chrono_literals;
constexpr auto MiB = 1U << 20;

// Block one registration at the worker to put subsequent commands in flight
// deterministically, without sleeping or fabricating protocol replies.
struct Producer final : model::MultimodalPreprocessor {
    std::atomic<bool> blocked{false}, entered{false}, decoding{false}, hold_decode{false},
        ignore_cancel{false};
    std::mutex guard_mu;
    std::unordered_map<std::uint64_t, std::weak_ptr<void>> guards;

    std::weak_ptr<void> guard_for(std::uint64_t mrope_handle) {
        std::lock_guard lock(guard_mu);
        auto it = guards.find(mrope_handle);
        return it == guards.end() ? std::weak_ptr<void>{} : it->second;
    }

    std::shared_ptr<void> register_remote(const model::VisionRegistration& reg) override {
        if (blocked) {
            entered          = true;
            const auto limit = std::chrono::steady_clock::now() + 5s;
            while (blocked && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
        }
        auto g = std::make_shared<model::VisionRegistration>(reg);
        {
            std::lock_guard lock(guard_mu);
            guards[reg.mrope_handle] = g;
        }
        return g;
    }

    model::MultimodalExpandResult expand(const model::MultimodalExpandInput&) override {
        throw std::logic_error("unexpected expansion on worker");
    }

    bool is_slice_ready(const model::MultimodalSliceRef&, std::uint32_t,
                        std::uint32_t) const override {
        return false;
    }

    void materialize_slices(std::span<const model::MultimodalSliceRef>,
                            const std::function<bool()>& cancelled) override {
        decoding         = true;
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (hold_decode && (ignore_cancel || !cancelled()) &&
               std::chrono::steady_clock::now() < limit)
            std::this_thread::yield();
    }

    void release_slices(std::span<const model::MultimodalSliceRef>) override {}
};

auto snapshot(std::size_t bytes) {
    auto data = std::make_shared<media::CompressedMedia>();
    data->bytes.resize(bytes);
    for (std::size_t i = 0; i < bytes; ++i) data->bytes[i] = i * 31 + (i >> 20);
    data->content_hash = hash128(std::as_bytes(std::span(data->bytes)));
    return data;
}

void until(auto predicate) {
    const auto limit = std::chrono::steady_clock::now() + 3s;
    while (!predicate() && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
    REQUIRE(predicate());
}

TEST_CASE("Independent DP media sessions deduplicate, repair, cancel and fail pending windows") {
    Producer producer;
    MediaTransferHub hub("127.0.0.1", 2);
    auto client =
        std::make_unique<MediaTransferClient>("127.0.0.1", hub.port(), 1, producer, 0, 3000);
    hub.wait_connected(3s);
    CHECK(hub.peer_alive(1));
    auto start = [&](std::uint64_t id, const auto& data) {
        auto reg          = std::make_shared<model::VisionRegistration>();
        reg->seq_len      = 4;
        reg->mrope_handle = 2 * id;
        reg->slices.push_back({2 * id + 1, data->content_hash, 0, 0, 4, 1, 4, 4});
        reg->items.push_back({2 * id + 1, data->content_hash, {}, data, {}});
        auto ready = std::make_shared<std::promise<std::string>>();
        auto f     = ready->get_future();
        hub.prepare(1, id, std::move(reg), {0, 4, 4},
                    [ready](auto e) { ready->set_value(std::move(e)); });
        return f;
    };
    const auto wait = [](auto& f) {
        REQUIRE(f.wait_for(3s) == std::future_status::ready);
        return f.get();
    };
    const auto shared = snapshot(5 * MiB + 17);
    SUBCASE("single flight shares all six chunks, including the short tail") {
        auto a = start(1, shared);
        auto b = start(2, shared);
        REQUIRE(wait(a).empty());
        REQUIRE(wait(b).empty());
        CHECK(hub.stats(1).chunks == 6);
        CHECK(client->stats().referenced_blobs == 1);
        hub.drop(1, 1);
        until([&] { return client->stats().requests == 1; });
        CHECK(client->stats().referenced_blobs == 1);
        auto c = start(3, shared);
        REQUIRE(wait(c).empty());
        CHECK(hub.stats(1).payload_bytes == shared->bytes.size());
        hub.drop(1, 2);
        hub.drop(1, 3);
    }
    SUBCASE("last drop crosses two registrations before the eviction reaches the hub") {
        auto a = start(1, shared);
        REQUIRE(wait(a).empty());
        producer.blocked = true;
        auto gate        = start(2, snapshot(37));
        until([&] { return producer.entered.load(); });
        hub.drop(1, 1);
        auto b = start(3, shared);
        auto c = start(4, shared);
        until([&] { return hub.stats(1).registrations == 4; });
        producer.blocked = false;
        REQUIRE(wait(gate).empty());
        REQUIRE(wait(b).empty());
        REQUIRE(wait(c).empty());
        CHECK(hub.stats(1).repairs == 2);
        CHECK(hub.stats(1).payload_bytes == 2 * shared->bytes.size() + 37);
        for (auto id : {2, 3, 4}) hub.drop(1, id);
    }
    SUBCASE("cancel a partial upload without consuming the remaining credits") {
        producer.blocked = true;
        auto gate        = start(1, snapshot(23));
        until([&] { return producer.entered.load(); });
        auto cancelled = start(2, shared);
        until([&] { return hub.stats(1).payload_bytes > 23; });
        hub.drop(1, 2);
        until([&] { return cancelled.wait_for(0s) == std::future_status::ready; });
        CHECK_THROWS_AS(cancelled.get(), std::future_error);
        producer.blocked = false;
        REQUIRE(wait(gate).empty());
        auto after = start(3, snapshot(23));
        REQUIRE(wait(after).empty());
        CHECK(hub.stats(1).payload_bytes < 23 + shared->bytes.size());
        CHECK(hub.stats(1).registrations == 2);
        hub.drop(1, 1);
        hub.drop(1, 3);
    }
    SUBCASE("lost producer completes every pending window and rejects new work") {
        producer.hold_decode = true;
        auto a               = start(1, shared);
        auto b               = start(2, shared);
        until([&] { return producer.decoding && client->stats().requests == 2; });
        client.reset();
        until([&] { return !hub.peer_alive(1); });
        auto c = start(3, shared);
        for (auto* f : {&a, &b, &c}) CHECK_FALSE(wait(*f).empty());
        return;
    }
    SUBCASE("post-ready disconnect retains worker guards until client teardown") {
        Producer isolated_producer;
        auto isolated_hub = std::make_unique<MediaTransferHub>("127.0.0.1", 2);
        auto isolated_client = std::make_unique<MediaTransferClient>(
            "127.0.0.1", isolated_hub->port(), 1, isolated_producer, 0, 3000);
        isolated_hub->wait_connected(3s);
        CHECK(isolated_hub->peer_alive(1));
        auto reg          = std::make_shared<model::VisionRegistration>();
        reg->seq_len      = 4;
        reg->mrope_handle = 202;
        reg->slices.push_back({203, shared->content_hash, 0, 0, 4, 1, 4, 4});
        reg->items.push_back({203, shared->content_hash, {}, shared, {}});
        auto ready = std::make_shared<std::promise<std::string>>();
        auto fut   = ready->get_future();
        isolated_hub->prepare(1, 101, std::move(reg), {0, 4, 4},
                              [ready](auto e) { ready->set_value(std::move(e)); });
        REQUIRE(wait(fut).empty());
        const auto weak_guard = isolated_producer.guard_for(202);
        REQUIRE_FALSE(weak_guard.expired());
        // Transport drop after Ready must not release registered guards before worker loop drains.
        isolated_hub.reset();
        until([&] { return isolated_client->stats().requests == 0; });
        CHECK_FALSE(weak_guard.expired());
        // Destroying client after drain releases retained guards cleanly.
        isolated_client.reset();
        CHECK(weak_guard.expired());
    }
    SUBCASE("drop during active decode keeps guard alive until decode thread exits") {
        producer.hold_decode   = true;
        producer.ignore_cancel = true;
        auto a                 = start(1, shared);
        until([&] { return producer.decoding && client->stats().requests == 1; });
        const auto weak_guard = producer.guard_for(2);
        REQUIRE_FALSE(weak_guard.expired());
        hub.drop(1, 1);
        until([&] { return client->stats().requests == 0; });
        // In-flight decode still holds its captured guard even after MediaDrop erased request state.
        CHECK_FALSE(weak_guard.expired());
        producer.hold_decode   = false;
        producer.ignore_cancel = false;
        until([&] { return weak_guard.expired(); });
        until([&] { return a.wait_for(0s) == std::future_status::ready; });
        CHECK_THROWS_AS(a.get(), std::future_error);
    }
    until([&] { return client->stats().requests == 0; });
    const auto final = client->stats();
    CHECK(final.referenced_blobs == 0);
    CHECK(final.cold_bytes == 0);
    CHECK(final.partial_bytes == 0);
}
} // namespace
